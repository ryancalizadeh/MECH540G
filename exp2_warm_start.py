"""Experiment 2 (Sec. V, item 2; Problem 1): solve effort vs. perturbation of the warm start.

A reference closed loop (IPOPT, solved to convergence) provides the measured states x_t
and the solutions of the OCPs along it.  For each sampling instant t, the warm start is the
shifted solution of the OCP at t-1 (Sec. II-A), and i.i.d. Gaussian noise of standard
deviation sigma is added to its primal part z (the multipliers are kept).  Every solver
gets exactly the same perturbed warm start and solves the OCP at x_t to convergence.
A cold start (z = 0, no multipliers) is included as a reference.

Outputs: results/exp2_warm_start.{png,pdf}, results/exp2_warm_start.csv
"""
import argparse
import csv
import os
import warnings

import numpy as np

from mpc_compare import CartPoleOCP, WarmStart
from mpc_compare.closed_loop import simulate
from mpc_compare.plotting import SOLVER_ORDER, save, setup, style
from mpc_compare.scenarios import CONFIG, X_INIT
from mpc_compare.solvers import IpoptSolver, default_solvers

warnings.filterwarnings("ignore")

SIGMAS = [0.0, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=40, help="length of the reference closed loop")
    ap.add_argument("--seeds", type=int, default=3, help="noise draws per (t, sigma)")
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th sampling instant")
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot-only", action="store_true", help="re-plot from the saved CSV")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "exp2_warm_start.csv")
    if args.plot_only:
        with open(csv_path) as f:
            rows = []
            for r in csv.DictReader(f):
                r["sigma"] = r["sigma"] if r["sigma"] == "cold" else float(r["sigma"])
                for key in ("iters", "converged", "n_factor", "seed", "t"):
                    r[key] = int(r[key])
                for key in ("time", "kkt", "dist_to_ref"):
                    r[key] = float(r[key])
                rows.append(r)
        summarize_and_plot(rows, args.out)
        return

    ocp = CartPoleOCP(CONFIG)
    ref = simulate(ocp, IpoptSolver(), X_INIT, args.T, max_iter=500, warm_start=True,
                   keep_solutions=True)
    assert ref.converged.all()
    instants = list(range(1, args.T, args.stride))
    solvers = default_solvers()
    rng = np.random.default_rng(12345)

    rows = []
    for sigma in SIGMAS + ["cold"]:
        for seed in range(args.seeds if sigma != "cold" else 1):
            for t in instants:
                x_t = ref.X[t]
                if sigma == "cold":
                    warm = None
                else:
                    prev = ref.sols[t - 1]
                    w = ocp.shift(prev.z, prev.lam, prev.y)
                    z = w.z + sigma * rng.standard_normal(ocp.nz)
                    warm = WarmStart(z=z, lam=w.lam, y=w.y)
                for s in solvers:
                    r = s.solve(ocp, x_t, warm, max_iter=args.max_iter)
                    rows.append(dict(
                        solver=s.name, sigma=sigma, seed=seed, t=t, iters=r.iters,
                        time=r.time, converged=int(r.converged), n_factor=r.n_factor,
                        kkt=ocp.kkt_error(r.z, r.lam, r.y, x_t),
                        dist_to_ref=float(np.max(np.abs(r.z - ref.sols[t].z))),
                    ))
        print(f"sigma = {sigma}: done", flush=True)

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize_and_plot(rows, args.out)


def summarize_and_plot(rows, out):
    # ---- summary table -------------------------------------------------------------
    levels = SIGMAS + ["cold"]
    labels = ["0", "1e-3", "3e-3", "0.01", "0.03", "0.1", "0.3", "1", "cold"]
    n_ocp = len({r["t"] for r in rows})
    n_seed = len({r["seed"] for r in rows})
    stats = {}
    print(f"\nMedian iterations | median wall time [ms] | converged fraction  "
          f"({n_ocp} OCPs x {n_seed} draws per sigma)")
    print(f"{'sigma':>7s} " + " ".join(f"{n:>26s}" for n in SOLVER_ORDER))
    for lev, lab in zip(levels, labels):
        line = f"{lab:>7s} "
        for name in SOLVER_ORDER:
            sel = [r for r in rows if r["solver"] == name and r["sigma"] == lev]
            it = np.array([r["iters"] for r in sel], float)
            tm = np.array([r["time"] for r in sel], float) * 1e3
            cv = np.mean([r["converged"] for r in sel])
            stats[(name, lab)] = (np.percentile(it, [25, 50, 75]), np.percentile(tm, [25, 50, 75]), cv)
            line += f"{np.median(it):8.1f} | {np.median(tm):7.2f} | {cv:4.2f}   "
        print(line)

    # ---- figure -------------------------------------------------------------------
    import matplotlib.pyplot as plt
    setup()
    fig, (ax_it, ax_t) = plt.subplots(1, 2, figsize=(7.16, 2.6))
    xs = np.arange(len(labels))
    for name in SOLVER_ORDER:
        st = style(name)
        for ax, k in ((ax_it, 0), (ax_t, 1)):
            q = np.array([stats[(name, lab)][k] for lab in labels])
            ax.plot(xs[:-1], q[:-1, 1], color=st["color"], ls=st["ls"], marker=st["marker"],
                    label=name)
            ax.fill_between(xs[:-1], q[:-1, 0], q[:-1, 2], color=st["color"], alpha=0.12, lw=0)
            # cold start: separate marker, not joined to the warm-start curve
            ax.errorbar(xs[-1], q[-1, 1], yerr=[[q[-1, 1] - q[-1, 0]], [q[-1, 2] - q[-1, 1]]],
                        color=st["color"], marker=st["marker"], ls="none", capsize=2)
    for ax in (ax_it, ax_t):
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.axvline(xs[-1] - 0.5, color="#cccccc", lw=0.8)
        ax.set_xlabel(r"warm-start perturbation $\sigma$")
    ax_it.set_ylabel("iterations to converge")
    ax_it.set_ylim(bottom=0)
    ax_t.set_ylabel("wall time [ms]")
    ax_t.set_yscale("log")
    ax_it.set_title("(a) iterations (median, IQR band)", loc="left")
    ax_t.set_title("(b) wall time (median, IQR band)", loc="left")
    ax_it.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.12), handlelength=2.6)
    save(fig, os.path.join(out, "exp2_warm_start"))
    print(f"\nwrote {out}/exp2_warm_start.png/.pdf/.csv")


if __name__ == "__main__":
    main()
