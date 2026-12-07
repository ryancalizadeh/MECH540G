"""Experiment 5 (early termination, cost): closed-loop cost under a wall-time budget.

Which method gives the lower closed-loop cost when the solver may run for only tau
milliseconds per sampling instant?  MPC runs in closed loop from a set of initial states.
At every sampling instant the solver gets a wall-time budget tau and the controller applies
the first input of the last iterate that was complete when tau ran out (an iteration that
finishes after the deadline is discarded; with no completed iteration, the starting point
itself is used).  Two ways of starting each OCP:

  * cold: z = 0, no multipliers (as in Exp. 3),
  * warm: the shifted primal-dual iterate from the previous sampling instant.

Only the handmade IPM and SQP are compared: they share the language (Python), the dense
linear algebra and the CasADi derivative code, so a wall-time budget compares the methods
rather than the implementations.  (IPOPT is compiled C++; OpenSQP has no deadline hook.)
Everything runs sequentially in one process so the timings are not distorted by contention.

Metric: closed-loop cost  sum_t x_t' Q x_t + R u_t^2  over T steps, divided by the cost of the
exact MPC (same solver, warm-started, solved to convergence).  Also recorded: whether the run
ends near the origin, the plant constraint violation, and the iterations completed per step.

Initial states: every point of the candidate grid (scenarios.candidate_initial_states) for
which the exact MPC stabilizes the plant without violating a constraint
(results/exp5_initial_states.csv).

Outputs: results/exp5_cost_budget.{png,pdf,csv}
"""
import argparse
import csv
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

BUDGETS_MS = [2, 4, 6, 8, 12, 16, 24, 32, 48]
EXACT = 500
STABLE_TOL = 0.15    # max |x_T| for a run to count as stabilized
SOLVERS = ["IPM (handmade)", "SQP (handmade)"]


def closed_loop_cost(Q, R, X, U):
    return float(sum(X[t] @ Q @ X[t] + R * U[t] ** 2 for t in range(len(U))))


def select_initial_states(T):
    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import constraint_violation, simulate
    from mpc_compare.scenarios import CONFIG, candidate_initial_states
    from mpc_compare.solvers import IpoptSolver

    ocp = CartPoleOCP(CONFIG)
    keep = []
    for x0 in candidate_initial_states():
        cl = simulate(ocp, IpoptSolver(), x0, T=T, max_iter=EXACT, warm_start=True)
        vs, vu = constraint_violation(ocp, cl.X, cl.U)
        if cl.converged.all() and np.abs(cl.X[-1]).max() < STABLE_TOL and max(vs.max(), vu.max()) == 0:
            keep.append(x0)
    return np.array(keep)


def run_all(ics, T):
    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import constraint_violation, simulate
    from mpc_compare.scenarios import CONFIG
    from mpc_compare.solvers import HandmadeIPM, HandmadeSQP

    ocp = CartPoleOCP(CONFIG)
    solvers = {"IPM (handmade)": HandmadeIPM(), "SQP (handmade)": HandmadeSQP()}
    for s in solvers.values():                      # warm-up (caches, first-call overhead)
        for _ in range(3):
            s.solve(ocp, ics[0], None, max_iter=EXACT)

    def one(name, x0, mode, tau_ms):
        kw = dict(max_iter=EXACT, warm_start=(mode != "cold"))
        if tau_ms is not None:
            kw["max_time"] = tau_ms / 1e3
        try:
            cl = simulate(ocp, solvers[name], x0, T, **kw)
            vs, vu = constraint_violation(ocp, cl.X, cl.U)
            return dict(cost=closed_loop_cost(ocp.Q, ocp.cfg.R, cl.X, cl.U),
                        final_state_norm=float(np.abs(cl.X[-1]).max()),
                        violation_sum=float(np.maximum(vs, vu).sum()),
                        mean_iters=float(cl.iters.mean()),
                        frac_zero_iters=float(np.mean(cl.iters == 0)),
                        mean_time_ms=float(cl.times.mean() * 1e3))
        except Exception:  # noqa: BLE001  (a solver failure ends the run)
            return dict(cost=float("nan"), final_state_norm=float("nan"),
                        violation_sum=float("nan"), mean_iters=float("nan"),
                        frac_zero_iters=float("nan"), mean_time_ms=float("nan"))

    rows = []
    # exact reference, then the budgets.  Interleave the two solvers inside every
    # (budget, initial state) so slow drifts in machine load hit both equally.
    for i, x0 in enumerate(ics):
        for name in SOLVERS:
            rows.append(dict(solver=name, mode="exact", budget_ms=0, ic=i, **one(name, x0, "exact", None)))
    for mode in ("cold", "warm"):
        for tau in BUDGETS_MS:
            for i, x0 in enumerate(ics):
                for name in SOLVERS:
                    rows.append(dict(solver=name, mode=mode, budget_ms=tau, ic=i, **one(name, x0, mode, tau)))
            print(f"  {mode} start, budget {tau:3d} ms: done", flush=True)
    return rows


def summarize_and_plot(rows, out):
    from mpc_compare.plotting import save, setup, style

    exact = {(r["solver"], r["ic"]): r["cost"] for r in rows if r["mode"] == "exact"}
    for r in rows:
        r["cost_ratio"] = r["cost"] / exact[(r["solver"], r["ic"])]
    n_ic = len({r["ic"] for r in rows})
    spread = max(abs(exact[(SOLVERS[1], i)] / exact[(SOLVERS[0], i)] - 1) for i in range(n_ic))
    print(f"\n{n_ic} initial states; exact-MPC cost agrees between the solvers to {spread:.1e} (relative)")

    agg = {}
    for mode in ("cold", "warm"):
        print(f"\n{mode} start: median cost ratio [IQR] | worst | not stabilized | violating | "
              f"iters/step | steps with 0 iters")
        print(f"{'tau':>5s} " + " ".join(f"{n:>58s}" for n in SOLVERS))
        for tau in BUDGETS_MS:
            line = f"{tau:3d}ms "
            for name in SOLVERS:
                sel = [r for r in rows if r["solver"] == name and r["mode"] == mode and r["budget_ms"] == tau]
                c = np.array([r["cost_ratio"] for r in sel])
                fin = np.array([r["final_state_norm"] for r in sel])
                v = np.array([r["violation_sum"] for r in sel])
                it = np.nanmean([r["mean_iters"] for r in sel])
                z0 = np.nanmean([r["frac_zero_iters"] for r in sel])
                bad = int(np.sum(~(fin < STABLE_TOL)))
                nv = int(np.sum(v > 1e-6))
                q = np.nanpercentile(c, [25, 50, 75])
                agg[(name, mode, tau)] = q
                line += (f"{q[1]:7.3f} [{q[0]:6.3f},{q[2]:7.3f}] {np.nanmax(c):8.2f} {bad:2d}/{len(c):<2d} "
                         f"{nv:2d}/{len(c):<2d} {it:5.1f} {100 * z0:5.0f}%  ")
            print(line)

    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, mode in zip(axes, ("cold", "warm")):
        for name in SOLVERS:
            st = style(name)
            q = np.array([agg[(name, mode, t)] for t in BUDGETS_MS])
            ax.plot(BUDGETS_MS, q[:, 1], color=st["color"], ls=st["ls"], marker=st["marker"], label=name)
            ax.fill_between(BUDGETS_MS, q[:, 0], q[:, 2], color=st["color"], alpha=0.15, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS_MS)
        ax.set_xticklabels([str(t) for t in BUDGETS_MS])
        ax.minorticks_off()
        ax.set_xlabel(r"wall-time budget $\tau$ per sampling instant [ms]")
        ax.set_yscale("log")
        ax.axhline(1.0, color="#9c9c9c", lw=0.8)
        ax.set_title(f"({'a' if mode == 'cold' else 'b'}) {mode} start", loc="left")
    axes[0].set_ylabel("closed-loop cost / exact MPC")
    axes[0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.1), handlelength=2.6)
    fig.text(0.5, -0.1, f"median and IQR over {n_ic} initial states; the last iterate finished "
             "within the budget is applied", ha="center", fontsize=7.5, color="#666666")
    save(fig, os.path.join(out, "exp5_cost_budget"))
    print(f"\nwrote {out}/exp5_cost_budget.png/.pdf/.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot-only", action="store_true", help="re-plot from the saved CSV")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "exp5_cost_budget.csv")

    if args.plot_only:
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for key in ("budget_ms", "ic"):
                r[key] = int(r[key])
            for key in ("cost", "final_state_norm", "violation_sum", "mean_iters",
                        "frac_zero_iters", "mean_time_ms"):
                r[key] = float(r[key])
        summarize_and_plot(rows, args.out)
        return

    import mpc_compare  # noqa: F401  (single-threaded BLAS)

    ic_file = os.path.join(args.out, "exp5_initial_states.csv")
    if os.path.exists(ic_file):
        ics = np.atleast_2d(np.loadtxt(ic_file, delimiter=",", skiprows=1))
    else:
        ics = select_initial_states(args.T)
        np.savetxt(ic_file, ics, delimiter=",", header="q1,q2,dq1,dq2", comments="")
    print(f"{len(ics)} initial states (see {ic_file})", flush=True)

    rows = run_all(ics, args.T)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize_and_plot(rows, args.out)


if __name__ == "__main__":
    main()
