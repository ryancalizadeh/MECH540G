"""Experiment 6 (how constrained the problem is): solver work vs. number of active constraints.

At a fixed horizon (N = 20, so a fixed problem size), the number of inequality constraints
active at the solution is varied by tightening the input limit |u| <= u_max and by starting
from different initial states.  For every OCP along a reference closed loop (IPOPT,
warm-started, solved to convergence), each solver solves the OCP to convergence from a cold
start (z = 0) and from the warm start (shifted previous solution, primal and dual), and its
work is recorded against the number of active bounds at the reference solution.

Solvers and work measures:
  * IPM (handmade)            : Newton iterations (one KKT factorization each)
  * SQP (handmade)            : exact Hessian, PDAS QP solver (changes many bounds per
                                iteration); SQP iterations and KKT factorizations
  * SQP (GN, quadprog)        : Gauss-Newton Hessian, Goldfarb-Idnani QP solver (classical
                                active-set method, one bound change per iteration, always
                                starts from the unconstrained minimizer); SQP iterations and
                                active-set changes summed over its QPs

Wall time is not compared: quadprog is compiled code, the other two are Python.

Initial states: results/exp5_initial_states.csv (run exp5_cost_budget.py first, or it is
regenerated here from the candidate grid).

Outputs: results/exp6_active_constraints.{png,pdf,csv}
"""
import argparse
import csv
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")

U_MAX = [3.0, 2.5, 2.0, 1.75, 1.5, 1.25]
EXACT = 500
BINS = [(0, 0), (1, 4), (5, 8), (9, 12), (13, 16), (17, 20), (21, 99)]
SOLVER_NAMES = ["IPM (handmade)", "SQP (handmade)", "SQP (GN, quadprog)"]


def n_active(ocp, z, y, tol=1e-6):
    up = np.isfinite(ocp.ub) & (np.abs(z - ocp.ub) < 1e-5) & (y > tol)
    lo = np.isfinite(ocp.lb) & (np.abs(z - ocp.lb) < 1e-5) & (y < -tol)
    return int(np.sum(up | lo))


def run(u_max, ics, T, stride):
    import mpc_compare  # noqa: F401  (single-threaded BLAS)
    from dataclasses import replace

    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import simulate
    from mpc_compare.scenarios import CONFIG
    from mpc_compare.solvers import HandmadeIPM, HandmadeSQP, IpoptSolver

    warnings.filterwarnings("ignore")
    ocp = CartPoleOCP(replace(CONFIG, u_max=u_max))
    solvers = [HandmadeIPM(), HandmadeSQP(), HandmadeSQP(qp="quadprog", hessian="gauss-newton")]
    rows = []
    for i, x0 in enumerate(ics):
        ref = simulate(ocp, IpoptSolver(), x0, T, max_iter=EXACT, warm_start=True, keep_solutions=True)
        for t in range(1, T, stride):
            if not (ref.converged[t] and ref.converged[t - 1]):
                continue
            x_t, sol, prev = ref.X[t], ref.sols[t], ref.sols[t - 1]
            na = n_active(ocp, sol.z, sol.y)
            starts = {"cold": None, "warm": ocp.shift(prev.z, prev.lam, prev.y)}
            for mode, ws in starts.items():
                for s in solvers:
                    try:
                        r = s.solve(ocp, x_t, ws, max_iter=EXACT)
                        qp = r.info.get("qp_as_changes", []) if isinstance(r.info, dict) else []
                        rec = dict(iters=r.iters, n_factor=r.n_factor, qp_changes=int(sum(qp)),
                                   converged=int(r.converged))
                    except Exception:  # noqa: BLE001
                        rec = dict(iters=-1, n_factor=-1, qp_changes=-1, converged=0)
                    rows.append(dict(solver=s.name, u_max=u_max, ic=i, t=t, mode=mode,
                                     n_active=na, **rec))
    print(f"  u_max = {u_max}: {len(rows) // 6} OCPs", flush=True)
    return rows


def work(r):
    """The work measure plotted for each solver (see module docstring)."""
    if r["solver"] == "SQP (GN, quadprog)":
        return r["qp_changes"]
    return r["n_factor"]


def summarize_and_plot(rows, out):
    from mpc_compare.plotting import save, setup

    rows = [r for r in rows if r["converged"] == 1]
    for mode in ("cold", "warm"):
        print(f"\n{mode} start: median per solve, by number of active constraints at the solution")
        print(f"{'active':>8s} {'#OCPs':>6s} | {'IPM iters':>9s} | {'SQP iters':>9s} {'factor.':>8s} | "
              f"{'GN-qp iters':>11s} {'AS changes':>10s} {'per QP':>7s}")
        for lo, hi in BINS:
            sel = lambda name: [r for r in rows if r["solver"] == name and r["mode"] == mode  # noqa: E731
                                and lo <= r["n_active"] <= hi]
            a, b, c = sel(SOLVER_NAMES[0]), sel(SOLVER_NAMES[1]), sel(SOLVER_NAMES[2])
            if not a:
                continue
            med = lambda xs: np.median(xs) if xs else float("nan")  # noqa: E731
            per_qp = [r["qp_changes"] / max(r["iters"], 1) for r in c]
            label = f"{lo}" if lo == hi else f"{lo}-{hi if hi < 99 else '+'}"
            print(f"{label:>8s} {len(a):6d} | {med([r['iters'] for r in a]):9.1f} | "
                  f"{med([r['iters'] for r in b]):9.1f} {med([r['n_factor'] for r in b]):8.1f} | "
                  f"{med([r['iters'] for r in c]):11.1f} {med([r['qp_changes'] for r in c]):10.1f} "
                  f"{med(per_qp):7.1f}")
    n_bad = {n: sum(1 for r in rows if r["solver"] == n) for n in SOLVER_NAMES}
    print(f"\nconverged solves per solver: {n_bad}")

    import matplotlib.pyplot as plt
    setup()
    colors = {"IPM (handmade)": "#00b894", "SQP (handmade)": "#f2a600", "SQP (GN, quadprog)": "#f47230"}
    markers = {"IPM (handmade)": "^", "SQP (handmade)": "D", "SQP (GN, quadprog)": "s"}
    labels = {"IPM (handmade)": "IPM (ours): factorizations",
              "SQP (handmade)": "SQP (ours, PDAS): factorizations",
              "SQP (GN, quadprog)": "SQP (quadprog): active-set changes"}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, mode in zip(axes, ("cold", "warm")):
        for name in SOLVER_NAMES:
            xs, q = [], []
            for lo, hi in BINS:
                w = [work(r) for r in rows if r["solver"] == name and r["mode"] == mode
                     and lo <= r["n_active"] <= hi]
                if len(w) >= 5:
                    xs.append(0.5 * (lo + min(hi, 24)))
                    q.append(np.percentile(w, [25, 50, 75]))
            q = np.array(q)
            ax.plot(xs, q[:, 1], color=colors[name], marker=markers[name], label=labels[name])
            ax.fill_between(xs, q[:, 0], q[:, 2], color=colors[name], alpha=0.15, lw=0)
        ax.set_xlabel("active constraints at the solution")
        ax.set_title(f"({'a' if mode == 'cold' else 'b'}) {mode} start", loc="left")
        ax.set_yscale("log")
    axes[0].set_ylabel("work per solve (median, IQR)")
    axes[0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.1), handlelength=2.0, fontsize=7)
    fig.text(0.5, -0.1, "N = 20 throughout; |u| limit from 3 down to 1.25 N and 28 initial states; "
             "each OCP solved to convergence", ha="center", fontsize=7.5, color="#666666")
    save(fig, os.path.join(out, "exp6_active_constraints"))
    print(f"\nwrote {out}/exp6_active_constraints.png/.pdf/.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    csv_path = os.path.join(args.out, "exp6_active_constraints.csv")
    if args.plot_only:
        rows = list(csv.DictReader(open(csv_path)))
        for r in rows:
            for k in ("ic", "t", "n_active", "iters", "n_factor", "qp_changes", "converged"):
                r[k] = int(r[k])
            r["u_max"] = float(r["u_max"])
        summarize_and_plot(rows, args.out)
        return

    ic_file = os.path.join(args.out, "exp5_initial_states.csv")
    if not os.path.exists(ic_file):
        from exp5_cost_budget import select_initial_states
        np.savetxt(ic_file, select_initial_states(args.T), delimiter=",", header="q1,q2,dq1,dq2",
                   comments="")
    ics = np.atleast_2d(np.loadtxt(ic_file, delimiter=",", skiprows=1))
    print(f"{len(ics)} initial states x {len(U_MAX)} input limits", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, u, ics, args.T, args.stride) for u in U_MAX]
        rows = [r for f in futures for r in f.result()]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize_and_plot(rows, args.out)


if __name__ == "__main__":
    main()
