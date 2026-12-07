"""Experiment 8 (early termination, IPOPT vs. OpenSQP): failed runs vs. iteration budget.

Closed-loop MPC from n random initial states.  Every OCP is cold-started (z = 0, no
multipliers) and the solver is stopped after k iterations; the first input of whatever
iterate it returns is applied.  A run FAILS if the plant violates a state or input
constraint at any step.

Initial states are drawn uniformly from a box around the upright equilibrium whose size is
set by --scale (the "initial disturbance"):

    |q1| <= 0.25 s,  |q2| <= min(0.6 s, 0.9),  |dq1| <= 0.5 s,  |dq2| <= 0.5 s

and kept only if the exactly solved MPC (IPOPT, warm-started, converged) stabilizes the plant
without any violation, so every failure is caused by stopping early.

Outputs: results/exp8_early_termination[_sS].{png,pdf,csv}, results/exp8_initial_states[_sS].csv
"""
import argparse
import csv
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")

SOLVERS = ["IPOPT", "OpenSQP"]
BUDGETS = list(range(1, 11))
EXACT = 500
STABLE_TOL = 0.15


def cost(Q, R, X, U):
    return float(sum(X[t] @ Q @ X[t] + R * U[t] ** 2 for t in range(len(U))))


def config(integrator):
    from dataclasses import replace
    from mpc_compare.scenarios import CONFIG
    return replace(CONFIG, integrator=integrator)


def select_initial_states(n, scale, T, seed, integrator="euler", max_tries=4000):
    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import constraint_violation, simulate
    from mpc_compare.scenarios import CONFIG
    from mpc_compare.solvers import IpoptSolver

    ocp = CartPoleOCP(config(integrator))
    rng = np.random.default_rng(seed)
    half = np.array([0.25 * scale, min(0.6 * scale, 0.9), 0.5 * scale, 0.5 * scale])
    keep, costs, tries = [], [], 0
    while len(keep) < n and tries < max_tries:
        tries += 1
        x0 = rng.uniform(-half, half)
        cl = simulate(ocp, IpoptSolver(), x0, T, max_iter=EXACT, warm_start=True)
        vs, vu = constraint_violation(ocp, cl.X, cl.U)
        if cl.converged.all() and np.abs(cl.X[-1]).max() < STABLE_TOL and max(vs.max(), vu.max()) == 0:
            keep.append(x0)
            costs.append(cost(ocp.Q, ocp.cfg.R, cl.X, cl.U))
    print(f"  kept {len(keep)} of {tries} sampled initial states", flush=True)
    return np.array(keep), np.array(costs)


def run(name, k, ics, T, warm=False, integrator="euler"):
    import mpc_compare  # noqa: F401  (single-threaded BLAS)
    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import constraint_violation, simulate
    from mpc_compare.scenarios import CONFIG
    from mpc_compare.solvers import default_solvers

    warnings.filterwarnings("ignore")
    ocp = CartPoleOCP(config(integrator))
    solver = {s.name: s for s in default_solvers()}[name]
    rows = []
    for i, x0 in enumerate(ics):
        try:
            cl = simulate(ocp, solver, x0, T, max_iter=k, warm_start=warm)
            vs, vu = constraint_violation(ocp, cl.X, cl.U)
            v = float(np.maximum(vs, vu).sum())
            c = cost(ocp.Q, ocp.cfg.R, cl.X, cl.U)
        except Exception:  # noqa: BLE001  (a crash counts as a failure)
            v, c = float("inf"), float("nan")
        rows.append(dict(solver=name, budget=k, ic=i, violation_sum=v, failed=int(v > 1e-6), cost=c))
    return rows


def summarize_and_plot(rows, exact_cost, n, scale, out, suffix):
    from mpc_compare.plotting import save, setup, style

    print(f"\nfailed runs (of {n}) | median cost / exact MPC   [scale {scale:g}]")
    print(f"{'k':>4s} " + " ".join(f"{s:>22s}" for s in SOLVERS))
    agg = {}
    for k in BUDGETS:
        line = f"{k:4d} "
        for s in SOLVERS:
            sel = [r for r in rows if r["solver"] == s and r["budget"] == k]
            nf = sum(r["failed"] for r in sel)
            ratio = np.nanmedian([r["cost"] / exact_cost[r["ic"]] for r in sel])
            agg[(s, k)] = (nf, ratio)
            line += f"{nf:10d} | {ratio:9.3f}  "
        print(line)

    import matplotlib.pyplot as plt
    setup()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for s in SOLVERS:
        st = style(s)
        ax.plot(BUDGETS, [agg[(s, k)][0] for k in BUDGETS], color=st["color"], marker=st["marker"],
                ls="-", label=s, clip_on=False, zorder=3)
    ax.set_xticks(BUDGETS)
    ax.set_ylim(0, n)
    ax.set_xlabel("iterations allowed, $k$")
    ax.set_ylabel("failed runs (#)")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    save(fig, os.path.join(out, f"exp8_early_termination{suffix}"))
    print(f"\nwrote {out}/exp8_early_termination{suffix}.png/.pdf/.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--scale", type=float, default=1.0, help="size of the initial-state box")
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warm", action="store_true", help="warm-start from the previous truncated iterate")
    ap.add_argument("--integrator", choices=("euler", "rk4"), default="euler")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    suffix = f"_s{args.scale:g}" + ("_warm" if args.warm else "") + ("_rk4" if args.integrator == "rk4" else "")
    import mpc_compare  # noqa: F401

    ics, exact_cost = select_initial_states(args.n, args.scale, args.T, args.seed, args.integrator)
    np.savetxt(os.path.join(args.out, f"exp8_initial_states{suffix}.csv"), ics, delimiter=",",
               header="q1,q2,dq1,dq2", comments="")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run, s, k, ics, args.T, args.warm, args.integrator) for s in SOLVERS for k in BUDGETS]
        rows = [r for f in futs for r in f.result()]
    for r in rows:
        r["exact_cost"] = exact_cost[r["ic"]]
    with open(os.path.join(args.out, f"exp8_early_termination{suffix}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize_and_plot(rows, exact_cost, len(ics), args.scale, args.out, suffix)


if __name__ == "__main__":
    main()
