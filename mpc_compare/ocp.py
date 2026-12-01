"""The OCP (Eq. ocp) for the cart-pole, transcribed into the NLP (Eq. nlp).

Decision vector z = (u_0, x_1, u_1, x_2, ..., u_{N-1}, x_N), so stage t occupies the
slice [5t, 5t+5) as (u_t, x_{t+1}).  The NLP is

    min J(z)   s.t.   g(z) = 0,   lb <= z <= ub,

where g_t(z) = x_{t+1} - f(x_t, u_t) (x_0 = measured state, a parameter) and the box
constraints lb <= z <= ub are the paper's inequality constraints c(z) <= 0 written as
c(z) = (z_B - ub_B, lb_B - z_B) over the bounded components B: |u_t| <= u_max for all t,
and |q1_t| <= q1_max, q2_min <= q2_t <= q2_max for t = 2..N (see MPCConfig for t = 1).
The terminal set is X_f = X and the terminal cost is the LQR cost-to-go x^T P x.

Multiplier conventions used throughout the package (match CasADi/IPOPT and the paper):
    L(z, lam, y) = J(z) + lam^T g(z) + y^T z,
    y_i = nu_ub_i - nu_lb_i   (y_i > 0: upper bound active, y_i < 0: lower bound active).
"""
from dataclasses import dataclass, field

import casadi as ca
import numpy as np
import scipy.linalg

from .cartpole import NU, NX, discrete_dynamics, linearize, make_plant, rk4_dynamics


@dataclass
class MPCConfig:
    h: float = 0.1                 # sampling period [s]
    N: int = 20                    # prediction horizon
    Q: tuple = (10.0, 5.0, 0.1, 0.1)   # stage weights on (q1, q2, dq1, dq2)
    R: float = 0.1                 # stage weight on u
    u_max: float = 3.0             # |u| <= u_max
    q1_max: float = 0.5            # |q1| <= q1_max   (pendulum angle)
    q2_min: float = -1.0           # cart position bounds
    q2_max: float = 1.0
    # With forward Euler, the positions (q1, q2) of x_1 equal q + h*dq of the *measured*
    # state and do not depend on any decision variable.  Bounding them adds nothing to the
    # OCP but makes it degenerate (LICQ fails whenever the cart rides a bound, since the
    # bound and the dynamics row of x_1 become linearly dependent) or infeasible (if the
    # measured state is about to leave the box).  They are therefore not bounded by default.
    constrain_x1_positions: bool = False
    # Prediction model: 'euler' (the paper, Eq. cartpole_dt) or 'rk4' (one RK4 step per
    # sampling period).  With 'rk4' the positions of x_1 depend on u_0 and are bounded.
    integrator: str = "euler"


class _Buffered:
    """Fast numpy evaluation of a CasADi Function through its zero-copy buffer interface.

    Converting dense DM outputs with np.asarray() goes element by element and was ~25% of
    the handmade solvers' run time.  All outputs must be dense.
    """

    def __init__(self, f):
        self.buf, self.trigger = f.buffer()
        self.args = [np.zeros(f.nnz_in(i)) for i in range(f.n_in())]
        self.res = [np.zeros(f.nnz_out(i)) for i in range(f.n_out())]
        self.shapes = [f.size_out(i) for i in range(f.n_out())]
        for i, a in enumerate(self.args):
            self.buf.set_arg(i, memoryview(a))
        for i, r in enumerate(self.res):
            self.buf.set_res(i, memoryview(r))

    def __call__(self, *inputs):
        for a, x in zip(self.args, inputs):
            a[:] = x
        self.trigger()
        out = []
        for r, (nr, nc) in zip(self.res, self.shapes):
            if nr == 1 and nc == 1:
                out.append(float(r[0]))
            elif nc == 1:
                out.append(r.copy())
            else:
                out.append(r.reshape(nc, nr).T.copy())   # CasADi stores column-major
        return out


@dataclass
class WarmStart:
    z: np.ndarray
    lam: np.ndarray = None
    y: np.ndarray = None


class CartPoleOCP:
    def __init__(self, cfg: MPCConfig = None):
        self.cfg = cfg = cfg or MPCConfig()
        N, h = cfg.N, cfg.h
        self.N = N
        self.nblk = NX + NU
        self.nz = N * self.nblk
        self.ng = N * NX

        Q = np.diag(cfg.Q)
        R = np.atleast_2d(cfg.R)
        A, B = linearize(h, cfg.integrator)
        P = scipy.linalg.solve_discrete_are(A, B, Q, R)
        self.Q, self.R, self.P = Q, R, P
        self.K_lqr = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)  # u = -K x
        self.plant = make_plant(h, cfg.integrator, substeps=1)   # the prediction model

        # ---- symbolic NLP -------------------------------------------------
        z = ca.SX.sym("z", self.nz)
        p = ca.SX.sym("x0", NX)
        lam = ca.SX.sym("lam", self.ng)
        J = 0
        g = []
        x_prev = p
        for t in range(N):
            u_t = z[self.iu(t)]
            x_next = z[self.ix(t + 1)]
            J += ca.mtimes([x_prev.T, Q, x_prev]) + cfg.R * u_t**2
            if cfg.integrator == "euler":
                f_next = discrete_dynamics(x_prev, u_t, h)
            else:
                f_next = rk4_dynamics(x_prev, u_t, h, substeps=1)
            g.append(x_next - f_next)
            x_prev = x_next
        J += ca.mtimes([x_prev.T, P, x_prev])
        g = ca.vertcat(*g)
        Lag = J + ca.dot(lam, g)

        self._sym = dict(z=z, p=p, J=J, g=g)
        d = ca.densify
        self._f_obj = _Buffered(ca.Function("obj", [z, p], [d(J)]))
        self._f_con = _Buffered(ca.Function("con", [z, p], [d(g)]))
        self._f_first = _Buffered(ca.Function(
            "first", [z, p], [d(J), d(ca.gradient(J, z)), d(g), d(ca.jacobian(g, z))]))
        self._f_hess = _Buffered(ca.Function("lag_hess", [z, p, lam], [d(ca.hessian(Lag, z)[0])]))
        self._f_grad = _Buffered(ca.Function("obj_grad", [z, p], [d(ca.gradient(J, z))]))
        self._f_jac = _Buffered(ca.Function("con_jac", [z, p], [d(ca.jacobian(g, z))]))

        # ---- bounds -------------------------------------------------------
        lb = np.full(self.nz, -np.inf)
        ub = np.full(self.nz, np.inf)
        for t in range(N):
            iu = self.iu(t)
            lb[iu], ub[iu] = -cfg.u_max, cfg.u_max
            if t == 0 and cfg.integrator == "euler" and not cfg.constrain_x1_positions:
                continue
            ix = self.ix(t + 1)
            lb[ix[0]], ub[ix[0]] = -cfg.q1_max, cfg.q1_max
            lb[ix[1]], ub[ix[1]] = cfg.q2_min, cfg.q2_max
        self.lb, self.ub = lb, ub
        self.idx_lb = np.flatnonzero(np.isfinite(lb))
        self.idx_ub = np.flatnonzero(np.isfinite(ub))

    # ---- layout helpers -------------------------------------------------
    def iu(self, t):
        """Index of u_t in z (t = 0..N-1)."""
        return self.nblk * t

    def ix(self, t):
        """Indices of x_t in z (t = 1..N)."""
        start = self.nblk * (t - 1) + NU
        return list(range(start, start + NX))

    def unpack(self, z, x0):
        """Return (X, U) with X of shape (N+1, NX) including x0 and U of shape (N, NU)."""
        blocks = np.asarray(z).reshape(self.N, self.nblk)
        U = blocks[:, :NU]
        X = np.vstack([x0, blocks[:, NU:]])
        return X, U

    def first_input(self, z):
        return float(z[self.iu(0)])

    # ---- numerical callbacks ---------------------------------------------
    def first_order(self, z, x0):
        """(J, grad J, g, dg/dz) as numpy arrays.  dg/dz has shape (ng, nz)."""
        J, gJ, g, A = self._f_first(z, x0)
        return J, gJ, g, A

    def objective(self, z, x0):
        return self._f_obj(z, x0)[0]

    def constraints(self, z, x0):
        return self._f_con(z, x0)[0]

    def gradient(self, z, x0):
        return self._f_grad(z, x0)[0]

    def jacobian(self, z, x0):
        return self._f_jac(z, x0)[0]

    def hessian(self, z, x0, lam):
        """Hessian of the Lagrangian J + lam^T g (the bounds are affine)."""
        return self._f_hess(z, x0, lam)[0]

    # ---- warm/cold starts --------------------------------------------------
    def cold_start(self, x0=None):
        """'No warm start': all inputs and predicted states at the origin, no multipliers.

        Each solver then initializes its own multipliers with its default cold-start rule.
        """
        return WarmStart(z=np.zeros(self.nz), lam=None, y=None)

    def shift(self, z, lam=None, y=None):
        """Shift a solution forward by one stage (Sec. II-A) to warm start the next OCP.

        The new tail input is the LQR terminal control law applied to x_N.
        Multipliers are shifted in the same way and the last block is repeated.
        """
        nb = self.nblk
        blocks = np.asarray(z, dtype=float).reshape(self.N, nb)
        xN = blocks[-1, NU:]
        uN = np.clip(-self.K_lqr @ xN, -self.cfg.u_max, self.cfg.u_max)
        xN1 = self.plant(xN, uN)
        new = np.vstack([blocks[1:], np.concatenate([uN, xN1])]).ravel()
        lam_new = y_new = None
        if lam is not None:
            lb = np.asarray(lam, dtype=float).reshape(self.N, NX)
            lam_new = np.vstack([lb[1:], lb[-1:]]).ravel()
        if y is not None:
            yb = np.asarray(y, dtype=float).reshape(self.N, nb)
            y_new = np.vstack([yb[1:], np.zeros((1, nb))]).ravel()
        return WarmStart(z=new, lam=lam_new, y=y_new)

    # ---- diagnostics --------------------------------------------------------
    def bound_violation(self, z):
        return np.maximum(0.0, np.maximum(np.asarray(z) - self.ub, self.lb - np.asarray(z)))

    def kkt_error(self, z, lam, y, x0):
        """Infinity-norm KKT residual of Eq. (kkt), used to score every solver uniformly."""
        _, gJ, g, A = self.first_order(z, x0)
        stat = gJ + A.T @ lam + y
        viol = self.bound_violation(z)
        y_up = np.maximum(y, 0.0)
        y_lo = np.maximum(-y, 0.0)
        with np.errstate(invalid="ignore"):
            comp_up = np.where(np.isfinite(self.ub), y_up * np.abs(self.ub - z), y_up)
            comp_lo = np.where(np.isfinite(self.lb), y_lo * np.abs(z - self.lb), y_lo)
        return max(
            np.max(np.abs(stat)),
            np.max(np.abs(g)),
            np.max(viol),
            np.max(comp_up),
            np.max(comp_lo),
        )
