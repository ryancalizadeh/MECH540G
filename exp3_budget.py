"""Experiment 3 (Sec. V, item 3; Problem 2): closed-loop constraint violation vs. budget.

MPC runs in closed loop without warm starting: every OCP starts from the cold start
z = 0 (no multipliers), the solver is stopped after k iterations, and the first input of
whatever iterate it returns is applied.  This is repeated for every solver, every budget k
and a set of initial states for which the exactly solved MPC is feasible, stabilizing,
violation-free, and has active state constraints.

Metrics (per closed-loop run, averaged over initial states):
  * violation:  sum over time of the largest plant constraint violation (rad / m / N),
  * cost ratio: closed-loop cost sum_t l(x_t, u_t) divided by that of the exact MPC.

--disturbance W adds i.i.d. uniform noise in [-W, W] to the plant's velocities each step
(the same realization for all solvers), which tests the 'margin' part of Prop. 3.

Outputs: results/exp3_budget[_wW].{png,pdf}, results/exp3_budget[_wW].csv,
         results/exp3_initial_states.csv
"""
import argparse
import csv
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")

BUDGETS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]
EXACT = 500   # 'exact' MPC: solved to convergence


def closed_loop_cost(ocp, X, U):
    return float(sum(X[t] @ ocp.Q @ X[t] + ocp.cfg.R * U[t] ** 2 for t in range(len(U))))


def run_solver(name, budgets, ics, disturbances, T):
    """Worker: all budgets and initial states for one solver (runs in its own process)."""
    import mpc_compare  # noqa: F401  (sets single-threaded BLAS)
    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import constraint_violation, simulate
    from mpc_compare.scenarios import CONFIG
    from mpc_compare.solvers import default_solvers

    warnings.filterwarnings("ignore")
    ocp = CartPoleOCP(CONFIG)
    solver = {s.name: s for s in default_solvers()}[name]
    rows = []
    for k in budgets:
        for i, (x0, w) in enumerate(zip(ics, disturbances)):
            cl = simulate(ocp, solver, x0, T, max_iter=k, warm_start=(k == EXACT),
                          disturbance=w)
            vs, vu = constraint_violation(ocp, cl.X, cl.U)
            v = np.maximum(vs, vu)
            rows.append(dict(
                solver=name, budget=k, ic=i, violation_sum=float(v.sum()),
                violation_max=float(v.max()), steps_violated=int((v > 1e-6).sum()),
                state_violation_sum=float(vs.sum()), input_violation_sum=float(vu.sum()),
                cost=closed_loop_cost(ocp, cl.X, cl.U),
                final_state_norm=float(np.abs(cl.X[-1]).max()),
                mean_solve_time=float(cl.times.mean()),
            ))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--n-ics", type=int, default=12)
    ap.add_argument("--disturbance", type=float, default=0.0,
                    help="bound W of the uniform velocity disturbance (0 = nominal, as in the paper)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot-only", action="store_true", help="re-plot from the saved CSV")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    W = args.disturbance
    suffix = f"_w{W:g}" if W > 0 else ""
    csv_path = os.path.join(args.out, f"exp3_budget{suffix}.csv")
    if args.plot_only:
        with open(csv_path) as f:
            rows = []
            for r in csv.DictReader(f):
                for key in ("budget", "ic", "steps_violated"):
                    r[key] = int(r[key])
                for key in r:
                    if key not in ("solver", "budget", "ic", "steps_violated"):
                        r[key] = float(r[key])
                rows.append(r)
        summarize_and_plot(rows, W, suffix, args.out)
        return

    from mpc_compare import CartPoleOCP
    from mpc_compare.plotting import SOLVER_ORDER
    from mpc_compare.scenarios import CONFIG, select_initial_states
    from mpc_compare.solvers import IpoptSolver

    ocp = CartPoleOCP(CONFIG)
    ic_file = os.path.join(args.out, "exp3_initial_states.csv")
    if os.path.exists(ic_file):
        ics = np.loadtxt(ic_file, delimiter=",", skiprows=1)
    else:
        ics = select_initial_states(ocp, IpoptSolver(), n=args.n_ics, T=args.T)
        np.savetxt(ic_file, ics, delimiter=",", header="q1,q2,dq1,dq2", comments="")
    print(f"{len(ics)} initial states (see {ic_file})")

    rng = np.random.default_rng(2024)
    disturbances = [
        np.column_stack([np.zeros((args.T, 2)), rng.uniform(-W, W, (args.T, 2))]) if W > 0 else None
        for _ in ics
    ]
    budgets = BUDGETS + [EXACT]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_solver, name, budgets, ics, disturbances, args.T)
                   for name in SOLVER_ORDER]
        rows = [r for f in futures for r in f.result()]

    # normalize the cost by the exact MPC's (same solver, same initial state)
    exact_cost = {(r["solver"], r["ic"]): r["cost"] for r in rows if r["budget"] == EXACT}
    for r in rows:
        r["cost_ratio"] = r["cost"] / exact_cost[(r["solver"], r["ic"])]

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize_and_plot(rows, W, suffix, args.out)


def summarize_and_plot(rows, W, suffix, out):
    from mpc_compare.plotting import SOLVER_ORDER, save, setup, style

    budgets = BUDGETS + [EXACT]
    labels = [str(k) for k in BUDGETS] + [r"$\infty$"]
    agg = {}
    print(f"\nMean (over initial states) closed-loop violation sum | runs with a violation | "
          f"median cost ratio   [disturbance W = {W:g}]")
    print(f"{'k':>6s} " + " ".join(f"{n:>27s}" for n in SOLVER_ORDER))
    for k, lab in zip(budgets, labels):
        line = f"{'inf' if k == EXACT else lab:>6s} "
        for name in SOLVER_ORDER:
            sel = [r for r in rows if r["solver"] == name and r["budget"] == k]
            v = np.array([r["violation_sum"] for r in sel])
            c = np.array([r["cost_ratio"] for r in sel])
            nviol = int(np.sum(v > 1e-6))
            agg[(name, lab)] = (v.mean(), v.std() / np.sqrt(len(v)), np.median(c),
                                np.percentile(c, 25), np.percentile(c, 75), nviol / len(v))
            line += f"{v.mean():9.4f} | {nviol:2d}/{len(v):<2d} | {np.median(c):7.2f}   "
        print(line)

    # ---- figure ----------------------------------------------------------------------
    import matplotlib.pyplot as plt
    setup()
    fig, (ax_v, ax_c) = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw=dict(wspace=0.3))
    xs = np.arange(len(labels))
    for i, name in enumerate(SOLVER_ORDER):
        st = style(name)
        a = np.array([agg[(name, lab)] for lab in labels])
        kw = dict(color=st["color"], ls=st["ls"], marker=st["marker"], label=name)
        ax_v.errorbar(xs + (i - 1.5) * 0.06, a[:, 0], yerr=a[:, 1], capsize=1.5, **kw)
        ax_c.plot(xs, a[:, 2], **kw)
        ax_c.fill_between(xs, a[:, 3], a[:, 4], color=st["color"], alpha=0.15, lw=0)
    for ax in (ax_v, ax_c):
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlabel(r"iteration budget $k$ per sampling instant")
    ax_v.set_yscale("symlog", linthresh=1e-2)
    ax_v.set_ylim(bottom=0)
    ax_v.set_ylabel("violation summed over time")
    ax_v.set_title("(a) closed-loop violation (mean, s.e.)", loc="left")
    ax_c.set_ylabel("closed-loop cost / exact MPC")
    ax_c.set_yscale("log")
    ax_c.set_title("(b) closed-loop cost (median, IQR band)", loc="left")
    ax_v.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.12), handlelength=2.6)
    fig.text(0.5, -0.1,
             r"cold start at every sampling instant; $\infty$ = solved to convergence "
             rf"(warm-started); plant disturbance bound $W$ = {W:g}",
             ha="center", fontsize=7.5, color="#666666")
    save(fig, os.path.join(out, f"exp3_budget{suffix}"))
    print(f"\nwrote {out}/exp3_budget{suffix}.png/.pdf/.csv")


if __name__ == "__main__":
    main()
