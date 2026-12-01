"""Experiment 1 (Sec. V, item 1): closed-loop trajectories with every solver.

Each OCP is warm-started from the shifted previous solution and solved to convergence.
All four solvers must produce the same, stable closed loop.

Outputs: results/exp1_closed_loop.{png,pdf}, results/exp1_closed_loop.csv
"""
import argparse
import csv
import os
import warnings

import numpy as np

from mpc_compare import CartPoleOCP
from mpc_compare.closed_loop import constraint_violation, simulate
from mpc_compare.plotting import BOUND, SOLVER_ORDER, save, setup, style
from mpc_compare.scenarios import CONFIG, X_INIT
from mpc_compare.solvers import default_solvers

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=50, help="closed-loop steps")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ocp = CartPoleOCP(CONFIG)
    runs = {}
    for solver in default_solvers():
        runs[solver.name] = simulate(ocp, solver, X_INIT, args.T, max_iter=500,
                                     warm_start=True, compute_kkt=True)

    ref = runs["IPOPT"]
    print(f"Initial state {X_INIT}, {args.T} steps of h = {CONFIG.h} s, warm-started, solved to convergence\n")
    print(f"{'solver':16s} {'conv':>5s} {'iters mean/max':>15s} {'median t [ms]':>14s} "
          f"{'max KKT':>9s} {'max|X-X_IPOPT|':>15s} {'max viol':>9s}")
    for name in SOLVER_ORDER:
        cl = runs[name]
        vs, vu = constraint_violation(ocp, cl.X, cl.U)
        print(f"{name:16s} {cl.converged.mean():5.2f} {cl.iters.mean():8.1f} / {cl.iters.max():3d} "
              f"{np.median(cl.times) * 1e3:14.2f} {cl.kkt.max():9.1e} "
              f"{np.abs(cl.X - ref.X).max():15.1e} {max(vs.max(), vu.max()):9.1e}")

    with open(os.path.join(args.out, "exp1_closed_loop.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["solver", "step", "time_s", "q1", "q2", "dq1", "dq2", "u", "iters",
                    "solve_time_s", "converged", "kkt"])
        for name in SOLVER_ORDER:
            cl = runs[name]
            for t in range(args.T):
                w.writerow([name, t, t * CONFIG.h, *cl.X[t], cl.U[t], cl.iters[t], cl.times[t],
                            int(cl.converged[t]), cl.kkt[t]])

    # ---- figure ----------------------------------------------------------------
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(4, 1, figsize=(3.5, 6.2), sharex=True)
    t_x = np.arange(args.T + 1) * CONFIG.h
    t_u = np.arange(args.T) * CONFIG.h
    panels = [
        (axes[0], r"angle $q_1$ [rad]", (-CONFIG.q1_max, CONFIG.q1_max)),
        (axes[1], r"cart $q_2$ [m]", (CONFIG.q2_min, CONFIG.q2_max)),
        (axes[2], r"input $u$ [N]", (-CONFIG.u_max, CONFIG.u_max)),
    ]
    for ax, label, bounds in panels:
        for b in bounds:
            ax.axhline(b, color=BOUND, lw=1.0, ls=":", zorder=0)
        ax.set_ylabel(label)
    for i, name in enumerate(SOLVER_ORDER):
        cl, st = runs[name], style(name)
        kw = dict(color=st["color"], ls=st["ls"], marker=st["marker"], markevery=(i, 4),
                  ms=4, lw=1.3, label=name)
        axes[0].plot(t_x, cl.X[:, 0], **kw)
        axes[1].plot(t_x, cl.X[:, 1], **kw)
        axes[2].step(t_u, cl.U, where="post", **kw)
        axes[3].plot(t_u, cl.iters, **kw)
    axes[3].set_ylabel("iterations / step")
    axes[3].set_xlabel("time [s]")
    axes[3].set_ylim(bottom=0)
    axes[0].legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=2.6)
    fig.align_ylabels(axes)
    save(fig, os.path.join(args.out, "exp1_closed_loop"))
    print(f"\nwrote {args.out}/exp1_closed_loop.png/.pdf/.csv")


if __name__ == "__main__":
    main()
