"""Experiment 4 (problem scale): solver effort and early-termination quality vs. horizon N.

The number of decision variables is n_z = N (n_x + n_u) = 5N, so the horizon N sets the
problem size.  Everything else (model, weights, constraints, h) is the main configuration.

Part A (wall clock, solved to convergence).  For each N, a reference closed loop (IPOPT,
warm-started, from the Exp. 1/2 initial state) provides the measured states x_t and the
OCP solutions along it.  At every `stride`-th sampling instant, each solver solves the OCP
at x_t to convergence from
    * the warm start: shifted previous solution, primal and dual (Exp. 2 with sigma = 0),
    * the cold start: z = 0, no multipliers.
Solves run sequentially in one process so that the wall times are not distorted by
contention.  Recorded: iterations, KKT factorizations (handmade solvers: one per IPM
iteration, one per active-set iteration of the SQP's QP solver) and wall time.

Part B (early termination, --budget k).  As Exp. 3: closed loop from the Exp. 3 initial
states, cold start at every sampling instant, each solver stopped after k iterations.
Recorded: plant constraint violation summed over time, and closed-loop cost relative to the
exact (warm-started, converged) MPC with the same solver and horizon.  Part B runs one
process per solver (only violation and cost are measured, not time).

Caveat for wall time: IPOPT is compiled C++ with a sparse (MUMPS) factorization whose cost
grows ~linearly in N.  The handmade solvers and OpenSQP use dense linear algebra (~N^3 per
factorization).  Compare wall time between the handmade IPM and SQP, and use iteration /
factorization counts for the algorithmic comparison.

Outputs: results/exp4_horizon.{png,pdf,csv}            (Part A)
         results/exp4_budget_horizon.{png,pdf,csv}     (Part B)
"""
import argparse
import csv
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

warnings.filterwarnings("ignore")

HORIZONS = [10, 20, 40, 80]
EXACT = 500


# ---------------------------------------------------------------------------------------
# Part A: wall clock vs N
# ---------------------------------------------------------------------------------------
def run_timing(horizons, T, stride, max_iter, solver_names=None):
    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import simulate
    from mpc_compare.scenarios import CONFIG, X_INIT
    from mpc_compare.solvers import IpoptSolver, default_solvers

    rows = []
    for N in horizons:
        ocp = CartPoleOCP(replace(CONFIG, N=N))
        ref = simulate(ocp, IpoptSolver(), X_INIT, T, max_iter=EXACT, warm_start=True,
                       keep_solutions=True)
        instants = [t for t in range(1, T, stride) if ref.converged[t - 1] and ref.converged[t]]
        solvers = [s for s in default_solvers() if solver_names is None or s.name in solver_names]
        # one untimed solve per solver first (CasADi/IPOPT setup, imports, caches)
        for s in solvers:
            _safe_solve(s, ocp, ref.X[0], None, max_iter)
        for t in instants:
            x_t = ref.X[t]
            prev = ref.sols[t - 1]
            starts = {"warm": ocp.shift(prev.z, prev.lam, prev.y), "cold": None}
            for start, ws in starts.items():
                for s in solvers:
                    r = _safe_solve(s, ocp, x_t, ws, max_iter)
                    rows.append(dict(
                        solver=s.name, N=N, nz=ocp.nz, t=t, start=start,
                        iters=r["iters"], n_factor=r["n_factor"], time=r["time"],
                        converged=int(r["converged"]),
                    ))
        print(f"N = {N:4d} (n_z = {ocp.nz}): {len(instants)} OCPs, "
              f"reference converged {ref.converged.mean():.2f}", flush=True)
    return rows


def _safe_solve(solver, ocp, x, warm, max_iter):
    try:
        r = solver.solve(ocp, x, warm, max_iter=max_iter)
        return dict(iters=r.iters, n_factor=r.n_factor, time=r.time, converged=r.converged)
    except Exception:  # noqa: BLE001  (e.g. inertia correction failure)
        return dict(iters=max_iter, n_factor=-1, time=float("nan"), converged=False)


# ---------------------------------------------------------------------------------------
# Part B: early termination vs N
# ---------------------------------------------------------------------------------------
def run_budget(name, horizons, budget, ics, T):
    """Worker: one solver, all horizons and initial states."""
    import mpc_compare  # noqa: F401  (single-threaded BLAS)
    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import constraint_violation, simulate
    from mpc_compare.scenarios import CONFIG
    from mpc_compare.solvers import default_solvers

    warnings.filterwarnings("ignore")
    solver = {s.name: s for s in default_solvers()}[name]
    rows = []
    for N in horizons:
        ocp = CartPoleOCP(replace(CONFIG, N=N))
        for i, x0 in enumerate(ics):
            out = {}
            for label, k, warm in (("budget", budget, False), ("exact", EXACT, True)):
                try:
                    cl = simulate(ocp, solver, x0, T, max_iter=k, warm_start=warm)
                    vs, vu = constraint_violation(ocp, cl.X, cl.U)
                    v = np.maximum(vs, vu)
                    cost = float(sum(cl.X[t] @ ocp.Q @ cl.X[t] + ocp.cfg.R * cl.U[t] ** 2
                                     for t in range(T)))
                    out[label] = (float(v.sum()), cost, float(np.abs(cl.X[-1]).max()))
                except Exception:  # noqa: BLE001
                    out[label] = (float("nan"),) * 3
            rows.append(dict(
                solver=name, N=N, nz=ocp.nz, ic=i, budget=budget,
                violation_sum=out["budget"][0], cost=out["budget"][1],
                final_state_norm=out["budget"][2],
                exact_violation_sum=out["exact"][0], exact_cost=out["exact"][1],
                cost_ratio=out["budget"][1] / out["exact"][1],
            ))
        print(f"  {name}: N = {N} done", flush=True)
    return rows


# ---------------------------------------------------------------------------------------
def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("solver", "start"):
                r[k] = float(v)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _xaxis(ax, horizons):
    ax.set_xscale("log", base=2)
    ax.set_xticks(horizons)
    ax.set_xticklabels([f"{N}\n({5 * N})" for N in horizons])
    ax.minorticks_off()
    ax.set_xlabel(r"horizon $N$  ($n_z$)")


def summarize_timing(rows, out):
    from mpc_compare.plotting import SOLVER_ORDER as ALL_SOLVERS, save, setup, style

    SOLVER_ORDER = [n for n in ALL_SOLVERS if any(r["solver"] == n for r in rows)]
    any_handmade = any("handmade" in n for n in SOLVER_ORDER)
    horizons = sorted({int(r["N"]) for r in rows})
    med = {}
    for start in ("warm", "cold"):
        print(f"\nPart A, {start} start: median iterations | KKT factorizations | wall time [ms] "
              f"| converged fraction")
        print(f"{'N':>5s} " + " ".join(f"{n:>30s}" for n in SOLVER_ORDER))
        for N in horizons:
            line = f"{N:5d} "
            for name in SOLVER_ORDER:
                sel = [r for r in rows if r["solver"] == name and r["N"] == N and r["start"] == start]
                it = np.array([r["iters"] for r in sel])
                nf = np.array([r["n_factor"] for r in sel])
                tm = np.array([r["time"] for r in sel]) * 1e3
                cv = np.mean([r["converged"] for r in sel])
                med[(name, start, N)] = (np.percentile(it, [25, 50, 75]),
                                         np.percentile(nf, [25, 50, 75]),
                                         np.nanpercentile(tm, [25, 50, 75]), cv)
                nf_s = f"{np.median(nf):5.0f}" if np.median(nf) >= 0 else "    -"
                line += f"{np.median(it):6.1f} | {nf_s} | {np.nanmedian(tm):8.1f} | {cv:4.2f}  "
            print(line)
        # log-log slope of median wall time in N
        line = "slope "
        for name in SOLVER_ORDER:
            y = np.array([med[(name, start, N)][2][1] for N in horizons])
            ok = np.isfinite(y) & (y > 0)
            slope = np.polyfit(np.log(np.array(horizons)[ok]), np.log(y[ok]), 1)[0] if ok.sum() > 1 else np.nan
            line += f"{'d log t / d log N = ' + format(slope, '.2f'):>30s}  "
        print(line)

    import matplotlib.pyplot as plt
    setup()
    ncol = 3 if any_handmade else 2
    fig, axes = plt.subplots(2, ncol, figsize=(7.16 if ncol == 3 else 5.8, 4.6), sharex=True,
                             gridspec_kw=dict(wspace=0.38, hspace=0.18))
    for row, start in enumerate(("warm", "cold")):
        for name in SOLVER_ORDER:
            st = style(name)
            kw = dict(color=st["color"], ls=st["ls"], marker=st["marker"], label=name)
            for col, idx in ((0, 2), (1, 0), (2, 1))[:ncol]:
                if idx == 1 and "handmade" not in name:
                    continue  # factorization counts only for the handmade solvers
                q = np.array([med[(name, start, N)][idx] for N in horizons])
                ax = axes[row, col]
                ax.plot(horizons, q[:, 1], **kw)
                ax.fill_between(horizons, q[:, 0], q[:, 2], color=st["color"], alpha=0.12, lw=0)
        axes[row, 0].set_ylabel(f"{start} start\n\nwall time [ms]")
        axes[row, 0].set_yscale("log")
        axes[row, 1].set_ylabel("iterations")
        axes[row, 1].set_ylim(bottom=0)
        if ncol == 3:
            axes[row, 2].set_ylabel("KKT factorizations")
            axes[row, 2].set_ylim(bottom=0)
    for ax in axes[1]:
        _xaxis(ax, horizons)
    axes[0, 0].set_title("(a) wall time per OCP", loc="left")
    axes[0, 1].set_title("(b) iterations", loc="left")
    if ncol == 3:
        axes[0, 2].set_title("(c) factorizations (handmade)", loc="left")
    axes[0, 0].legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.18), handlelength=2.6)
    fig.text(0.5, -0.04, "median and IQR over the OCPs along the closed loop, each solved to "
             "convergence; IPOPT uses sparse factorizations, the others dense",
             ha="center", fontsize=7.5, color="#666666")
    save(fig, os.path.join(out, "exp4_horizon"))
    print(f"\nwrote {out}/exp4_horizon.png/.pdf/.csv")


def summarize_budget(rows, out):
    from mpc_compare.plotting import SOLVER_ORDER, save, setup, style

    horizons = sorted({int(r["N"]) for r in rows})
    budget = int(rows[0]["budget"])
    agg = {}
    print(f"\nPart B, budget k = {budget}, cold start: mean violation sum | runs violating | "
          f"median cost ratio   [exact MPC violation sum in brackets]")
    print(f"{'N':>5s} " + " ".join(f"{n:>36s}" for n in SOLVER_ORDER))
    for N in horizons:
        line = f"{N:5d} "
        for name in SOLVER_ORDER:
            sel = [r for r in rows if r["solver"] == name and r["N"] == N]
            v = np.array([r["violation_sum"] for r in sel])
            ve = np.array([r["exact_violation_sum"] for r in sel])
            c = np.array([r["cost_ratio"] for r in sel])
            nv = int(np.sum(v > 1e-6))
            agg[(name, N)] = (np.nanmean(v), np.nanstd(v) / np.sqrt(len(v)),
                              np.nanpercentile(c, [25, 50, 75]))
            line += f"{np.nanmean(v):8.4f} | {nv:2d}/{len(v):<2d} | {np.nanmedian(c):6.2f} [{np.nanmean(ve):6.3f}]  "
        print(line)

    import matplotlib.pyplot as plt
    setup()
    fig, (ax_v, ax_c) = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw=dict(wspace=0.3))
    for i, name in enumerate(SOLVER_ORDER):
        st = style(name)
        kw = dict(color=st["color"], ls=st["ls"], marker=st["marker"], label=name)
        a = [agg[(name, N)] for N in horizons]
        xs = np.array(horizons) * 2 ** ((i - 1.5) * 0.03)
        ax_v.errorbar(xs, [x[0] for x in a], yerr=[x[1] for x in a], capsize=1.5, **kw)
        c = np.array([x[2] for x in a])
        ax_c.plot(horizons, c[:, 1], **kw)
        ax_c.fill_between(horizons, c[:, 0], c[:, 2], color=st["color"], alpha=0.15, lw=0)
    for ax in (ax_v, ax_c):
        _xaxis(ax, horizons)
    ax_v.set_yscale("symlog", linthresh=1e-2)
    ax_v.set_ylim(bottom=0)
    ax_v.set_ylabel("violation summed over time")
    ax_v.set_title(f"(a) closed-loop violation, budget $k$ = {budget}", loc="left")
    ax_c.set_yscale("log")
    ax_c.set_ylabel("closed-loop cost / exact MPC")
    ax_c.set_title(f"(b) closed-loop cost, budget $k$ = {budget}", loc="left")
    ax_v.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.12), handlelength=2.6)
    fig.text(0.5, -0.12, "cold start at every sampling instant; mean (s.e.) and median (IQR) "
             "over the Exp. 3 initial states", ha="center", fontsize=7.5, color="#666666")
    save(fig, os.path.join(out, "exp4_budget_horizon"))
    print(f"\nwrote {out}/exp4_budget_horizon.png/.pdf/.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    ap.add_argument("--T", type=int, default=40, help="closed-loop steps")
    ap.add_argument("--stride", type=int, default=2, help="Part A: every stride-th instant")
    ap.add_argument("--max-iter", type=int, default=EXACT)
    ap.add_argument("--budget", type=int, default=3, help="Part B iteration budget k")
    ap.add_argument("--part", choices=("A", "B", "both"), default="both")
    ap.add_argument("--solvers", nargs="+", default=None,
                    help="Part A: solver names to time (default: all four)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot-only", action="store_true", help="re-plot from the saved CSVs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path_a = os.path.join(args.out, "exp4_horizon.csv")
    path_b = os.path.join(args.out, "exp4_budget_horizon.csv")

    if args.part in ("A", "both"):
        if args.plot_only:
            rows = read_csv(path_a)
        else:
            import mpc_compare  # noqa: F401  (single-threaded BLAS)
            rows = run_timing(args.horizons, args.T, args.stride, args.max_iter, args.solvers)
            write_csv(path_a, rows)
        summarize_timing(rows, args.out)

    if args.part in ("B", "both"):
        if args.plot_only:
            rows = read_csv(path_b)
        else:
            from mpc_compare.plotting import SOLVER_ORDER
            ics = np.loadtxt(os.path.join(args.out, "exp3_initial_states.csv"), delimiter=",",
                             skiprows=1)
            print(f"\nPart B: {len(ics)} initial states, budget k = {args.budget}", flush=True)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_budget, name, args.horizons, args.budget, ics, args.T)
                           for name in SOLVER_ORDER]
                rows = [r for f in futures for r in f.result()]
            write_csv(path_b, rows)
        summarize_budget(rows, args.out)


if __name__ == "__main__":
    main()
