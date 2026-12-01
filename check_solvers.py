"""Sanity check: all four solvers solve the same OCP to the same KKT point.

Solves the OCP at the initial state of Experiment 1 from a cold start and from a
perturbed warm start, and compares every solver against IPOPT.
Exit code 1 if any solver fails to converge or disagrees with IPOPT by more than 1e-4.
"""
import sys
import warnings

import numpy as np

from mpc_compare import CartPoleOCP, WarmStart
from mpc_compare.scenarios import CONFIG, X_INIT
from mpc_compare.solvers import default_solvers

warnings.filterwarnings("ignore")


def main():
    ocp = CartPoleOCP(CONFIG)
    ok = True
    solvers = default_solvers()
    ref = solvers[0].solve(ocp, X_INIT, None, max_iter=500)
    rng = np.random.default_rng(0)
    warm = WarmStart(z=ref.z + 0.01 * rng.standard_normal(ocp.nz), lam=ref.lam, y=ref.y)
    for label, ws in (("cold start", None), ("warm start (sigma = 0.01)", warm)):
        print(f"\n{label}:  nz = {ocp.nz}, ng = {ocp.ng}, bounded variables = {ocp.idx_ub.size}")
        print(f"{'solver':16s} {'iters':>5s} {'conv':>5s} {'time [ms]':>9s} {'KKT':>9s} "
              f"{'J':>11s} {'max|z - z_IPOPT|':>17s}")
        for s in solvers:
            r = s.solve(ocp, X_INIT, ws, max_iter=500)
            kkt = ocp.kkt_error(r.z, r.lam, r.y, X_INIT)
            dz = np.max(np.abs(r.z - ref.z))
            print(f"{s.name:16s} {r.iters:5d} {str(r.converged):>5s} {r.time * 1e3:9.1f} "
                  f"{kkt:9.1e} {ocp.objective(r.z, X_INIT):11.6f} {dz:17.1e}")
            ok &= r.converged and dz < 1e-4
    print("\nOK" if ok else "\nFAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
