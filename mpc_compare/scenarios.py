"""Scenario definitions shared by the experiments."""
import numpy as np

from .closed_loop import constraint_violation, simulate
from .ocp import MPCConfig

# Main configuration (see MPCConfig for the meaning of each field).
CONFIG = MPCConfig()

# Experiments 1 and 2: pendulum tilted towards the near cart bound.  Catching it requires
# a saturated push and the cart has to ride its position bound (state constraint active).
X_INIT = np.array([0.25, 0.4, 0.0, 0.0])

T_SIM = 40          # closed-loop steps (4 s)


def candidate_initial_states():
    """Grid of initial states near the constraints (pendulum tilt, cart offset, cart velocity)."""
    cands = []
    for q1 in (-0.25, -0.1, 0.1, 0.25):
        for q2 in (-0.6, -0.3, 0.3, 0.6):
            for dq2 in (-0.5, 0.0, 0.5):
                cands.append((q1, q2, 0.0, dq2))
    return np.array(cands)


def select_initial_states(ocp, reference_solver, n=12, T=T_SIM, plant=None):
    """Initial states for Experiment 3.

    Kept if the exactly solved MPC (warm-started reference solver) stabilizes the plant
    without any constraint violation (so violations under a budget are due to the inexact
    solve) and a state constraint is active in at least one of the solved OCPs.
    """
    state_idx = [i for k in range(2, ocp.N + 1) for i in ocp.ix(k)[:2]]
    keep = []
    for x0 in candidate_initial_states():
        cl = simulate(ocp, reference_solver, x0, T=T, max_iter=500, warm_start=True,
                      keep_solutions=True, plant=plant)
        vs, vu = constraint_violation(ocp, cl.X, cl.U)
        ok = cl.converged.all() and np.abs(cl.X[-1]).max() < 0.15 and max(vs.max(), vu.max()) == 0
        active = any(np.abs(r.y[state_idx]).max() > 1e-6 for r in cl.sols)
        if ok and active:
            keep.append(x0)
    keep = np.array(keep)
    if len(keep) > n:
        idx = np.round(np.linspace(0, len(keep) - 1, n)).astype(int)
        keep = keep[idx]
    return keep
