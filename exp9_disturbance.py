"""Experiment 9 (early termination under disturbances, IPOPT vs. OpenSQP).

Closed-loop MPC from 10 initial states (the first 10 of results/exp8_initial_states_s1.csv,
all handled by the exact MPC without violations when there is no disturbance).  At every
sampling instant the plant's velocities get a random kick,

    x_{t+1} = f(x_t, u_t) + (0, 0, w * r_t),    r_t ~ uniform[-1, 1]^2,

and each initial state is run at the kick levels w = w0, 2 w0, 4 w0, 8 w0 (10 runs per level,
40 in all).  The sequence r_t is fixed per initial state, so the levels differ only in scale and
every solver and budget sees exactly the same kicks.

Every OCP is cold-started and stopped after k iterations (k = 1..10); "exact" is the
warm-started MPC solved to convergence.  A run FAILS if the plant violates a state or input
constraint at any step (a solver crash also counts as a failure).

    --calibrate : run only the exact MPC for a range of w, to choose w0

Outputs: results/exp9_disturbance.{png,pdf,csv}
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
LEVELS = [1, 2, 4, 8]
N_IC = 10


def kicks(n_ic, T, seed=11):
    rng = np.random.default_rng(seed)
    r = rng.uniform(-1.0, 1.0, (n_ic, T, 2))
    out = np.zeros((n_ic, T, 4))
    out[:, :, 2:] = r
    return out                       # unit kicks; scaled by w per run


def run(name, k, ics, unit, w_list, T, plant_model="euler"):
    """Worker: one solver and one budget, every initial state at every kick level."""
    import mpc_compare  # noqa: F401  (single-threaded BLAS)
    from mpc_compare import CartPoleOCP
    from mpc_compare.cartpole import make_plant
    from mpc_compare.closed_loop import constraint_violation, simulate
    from mpc_compare.scenarios import CONFIG
    from mpc_compare.solvers import default_solvers

    warnings.filterwarnings("ignore")
    ocp = CartPoleOCP(CONFIG)
    plant = None if plant_model == "euler" else make_plant(CONFIG.h, "rk4", substeps=10)
    solver = {s.name: s for s in default_solvers()}[name]
    exact = k == EXACT
    rows = []
    for w in w_list:
        for i, x0 in enumerate(ics):
            try:
                cl = simulate(ocp, solver, x0, T, max_iter=k, warm_start=exact,
                              disturbance=w * unit[i], plant=plant)
                vs, vu = constraint_violation(ocp, cl.X, cl.U)
                v = float(np.maximum(vs, vu).sum())
            except Exception:  # noqa: BLE001
                v = float("inf")
            rows.append(dict(solver=name, budget=k, w=w, ic=i, violation_sum=v, failed=int(v > 1e-6)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w0", type=float, default=0.005)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--plant", choices=("euler", "rk4"), default="euler",
                    help="plant simulation: the Euler prediction model, or RK4 with 10 substeps")
    ap.add_argument("--n-ic", type=int, default=N_IC)
    ap.add_argument("--levels", type=float, nargs="+", default=LEVELS)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    import mpc_compare  # noqa: F401

    ics = np.loadtxt(os.path.join(args.out, "exp8_initial_states_s1.csv"), delimiter=",",
                     skiprows=1)[:args.n_ic]
    unit = kicks(len(ics), args.T)

    if args.calibrate:
        ws = [0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run, s, EXACT, ics, unit, [w], args.T) for s in SOLVERS for w in ws]
            rows = [r for f in futs for r in f.result()]
        print("exact MPC: failed runs (of 10) per kick bound w")
        for s in SOLVERS:
            print(f"  {s:8s} " + "  ".join(
                f"w={w:g}: {sum(r['failed'] for r in rows if r['solver'] == s and r['w'] == w)}"
                for w in ws))
        return

    w_list = [args.w0 * m for m in args.levels]
    suffix = "" if args.plant == "euler" else "_rk4plant"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run, s, k, ics, unit, w_list, args.T, args.plant)
                for s in SOLVERS for k in BUDGETS + [EXACT]]
        rows = [r for f in futs for r in f.result()]
    with open(os.path.join(args.out, f"exp9_disturbance{suffix}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    n_runs = len(w_list) * len(ics)
    print(f"failed runs (of {n_runs}); in brackets per kick level {[round(w, 4) for w in w_list]}   [plant: {args.plant}]")
    print(f"{'k':>5s} " + " ".join(f"{s:>26s}" for s in SOLVERS))
    for k in BUDGETS + [EXACT]:
        line = f"{'exact' if k == EXACT else k:>5} "
        for s in SOLVERS:
            per = [sum(r["failed"] for r in rows if r["solver"] == s and r["budget"] == k and r["w"] == w)
                   for w in w_list]
            line += f"{sum(per):8d}  {str(per):>16s}  "
        print(line)
    print(f"\nwrote {args.out}/exp9_disturbance{suffix}.csv")


if __name__ == "__main__":
    main()
