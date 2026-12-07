"""Closed-loop MPC simulation (plant = the same Euler model, as in the paper)."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClosedLoopResult:
    X: np.ndarray                  # (T+1, NX) plant states
    U: np.ndarray                  # (T,) applied inputs
    iters: np.ndarray              # (T,) solver iterations per step
    times: np.ndarray              # (T,) solver wall time per step
    converged: np.ndarray          # (T,) solver convergence flags
    kkt: np.ndarray = None         # (T,) KKT residual of the returned iterate
    sols: list = field(default_factory=list)


def constraint_violation(ocp, X, U):
    """Per-step violation of the plant's state (t = 1..T) and input (t = 0..T-1) constraints.

    Returns (state_violation, input_violation), arrays of shape (T,), in the units of the
    constrained quantity (rad for q1, m for q2, N for u); each entry is the largest
    violation at that step.
    """
    cfg = ocp.cfg
    q1, q2 = X[1:, 0], X[1:, 1]
    v_q1 = np.maximum(0.0, np.abs(q1) - cfg.q1_max)
    v_q2 = np.maximum(0.0, np.maximum(q2 - cfg.q2_max, cfg.q2_min - q2))
    v_u = np.maximum(0.0, np.abs(U) - cfg.u_max)
    return np.maximum(v_q1, v_q2), v_u


def simulate(ocp, solver, x_init, T, max_iter=200, warm_start=True, keep_solutions=False,
             compute_kkt=False, plant=None, disturbance=None, max_time=None):
    """Run MPC in closed loop.

    warm_start=True : each OCP is initialized with the shifted previous primal-dual solution.
    warm_start=False: each OCP is solved from the cold start of `ocp.cold_start`.
    max_iter        : the iteration budget per sampling instant.
    max_time        : optional wall-time budget per sampling instant [s] (handmade solvers).
    plant           : x+ = plant(x, u); defaults to the prediction model ocp.plant.
    disturbance     : optional (T, NX) array w_t added to the plant state, x+ = plant(x, u) + w_t.
    """
    plant = plant or ocp.plant
    x = np.asarray(x_init, dtype=float)
    X = [x]
    U, iters, times, conv, kkts, sols = [], [], [], [], [], []
    warm = None
    for t in range(T):
        budget = {} if max_time is None else {"max_time": max_time}
        res = solver.solve(ocp, x, warm if warm_start else None, max_iter=max_iter, **budget)
        u = ocp.first_input(res.z)
        if compute_kkt:
            kkts.append(ocp.kkt_error(res.z, res.lam, res.y, x))
        x = plant(x, np.array([u]))
        if disturbance is not None:
            x = x + disturbance[t]
        X.append(x)
        U.append(u)
        iters.append(res.iters)
        times.append(res.time)
        conv.append(res.converged)
        if keep_solutions:
            sols.append(res)
        if warm_start:
            warm = ocp.shift(res.z, res.lam, res.y)
    return ClosedLoopResult(
        X=np.array(X), U=np.array(U), iters=np.array(iters), times=np.array(times),
        converged=np.array(conv), kkt=np.array(kkts) if compute_kkt else None, sols=sols,
    )
